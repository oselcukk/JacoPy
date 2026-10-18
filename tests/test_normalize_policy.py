"""J-014 — one convergence policy for every normal form (CR-1, CR-2,
CR-6, CR-9, CR-10, CR-15) and J-017 CR-3 (the budget error survives
copy / deepcopy / pickle with real normalization payloads).

* the stop reason is STRUCTURAL (``StopReason``); no code reads
  ``detail``;
* ``FIXPOINT`` is reported exactly when one more round changes nothing
  (property test against an independent simulator of the same rewrite
  system, both loop shapes, every small round budget);
* every library normal-form helper raises
  ``NormalizationBudgetExceeded`` (a ``ProofFailure`` and a
  ``RuntimeError``) on every non-converged reason (policy table);
* no module reads ``stopped_by`` outside the policy (AST inventory).
"""

from __future__ import annotations

import ast
import copy
import pathlib
import pickle
import random

import pytest

import jacopy
from jacopy.core.expr import Integer, Rational, Sum, Symbol
from jacopy.errors import ProofFailure
from jacopy.proof import ProofStep
from jacopy.proof.normalize import (
    NormalForm,
    NormalizationBudgetExceeded,
    StopReason,
    normalize,
    require_normal_form,
)

# --------------------------------------------------------------------- #
# a pure rewrite system over symbols and its independent simulator      #
# --------------------------------------------------------------------- #


class _TableEngine:
    """``expand_once`` rewrites a symbol by a fixed table at the root (a
    pure function of the expression)."""

    definitions = ()

    def __init__(self, table):
        self.table = dict(table)

    def expand_once(self, expr):
        out = self.table.get(expr)
        if out is None:
            return expr, None
        return out, ProofStep(expr, out, rule="table")


def _table_pass(table):
    def p(expr, registry):
        return table.get(expr, expr)

    return p


def _sim_expand(table, x, max_steps):
    """(result, exhausted) of one expansion pass (the contract's step
    budget: ``max_steps`` rewrites, then one more probe)."""
    for _ in range(max_steps):
        if x not in table:
            return x, False
        x = table[x]
    return x, x in table


def _sim_round(rules, passes, x, max_steps, inner_rounds):
    """One pipeline round, simulated without the library: (after, ok)."""
    if inner_rounds is None:
        x, ex = _sim_expand(rules, x, max_steps)
        if ex:
            return x, False
        for p in passes:
            x = p.get(x, x)
        return x, True
    inner = x
    for _ in range(inner_rounds + 1):
        e, ex = _sim_expand(rules, inner, max_steps)
        if ex:
            return inner, False
        first = passes[0].get(e, e) if passes else e
        if first == inner:
            break
        inner = first
    else:
        return inner, False
    for p in passes[1:]:
        inner = p.get(inner, inner)
    return inner, True


def _random_system(rng, n):
    syms = [Symbol(f"s{i}") for i in range(n)]
    rules = {s: rng.choice(syms) for s in syms if rng.random() < 0.5}
    rules = {k: v for k, v in rules.items() if k != v}
    passes = []
    for _ in range(rng.randint(1, 2)):
        passes.append({s: rng.choice(syms) for s in syms if rng.random() < 0.4})
    return syms, rules, passes


@pytest.mark.parametrize("seed", range(120))
def test_fixpoint_is_reported_exactly_when_one_more_round_changes_nothing(seed):
    rng = random.Random(seed)
    syms, rules, passes = _random_system(rng, rng.randint(2, 6))
    eng = _TableEngine(rules)
    fns = tuple(_table_pass(p) for p in passes)
    for shape in (None, 1, 2, 3):
        for rounds in range(1, 5):
            for start in syms:
                nf = normalize(eng, start, None, rounds=rounds, max_steps=4, passes=fns, inner_rounds=shape)
                again, ok = _sim_round(rules, passes, nf.expr, 4, shape)
                if nf.stopped_by is StopReason.FIXPOINT:
                    assert ok and again == nf.expr, (seed, shape, rounds, start, nf)
                elif nf.stopped_by is StopReason.ROUNDS:
                    # honest: the budget ran out while the pipeline still moves
                    assert not (ok and again == nf.expr), (seed, shape, rounds, start, nf)
                else:
                    assert nf.stopped_by in (StopReason.STEPS, StopReason.INNER_ROUNDS)
                    assert not nf.converged


def test_cr2_a_fixpoint_reached_in_the_last_round_is_a_fixpoint():
    y, x = Symbol("y"), Symbol("x")
    eng = _TableEngine({y: x})
    for shape in (None, 64):
        nf = normalize(eng, y, None, rounds=1, inner_rounds=shape)
        assert nf.stopped_by is StopReason.FIXPOINT and nf.expr == x and nf.rounds == 1


def test_cr2_inner_witness_settles_without_an_extra_outer_round():
    # the inner loop settles on x, the remaining passes keep it: no second outer round
    y, x = Symbol("y"), Symbol("x")
    nf = normalize(_TableEngine({y: x}), y, None, rounds=5, inner_rounds=4)
    assert nf.stopped_by is StopReason.FIXPOINT and nf.rounds == 1


def test_the_verification_round_is_not_recorded_and_respects_the_step_budget():
    a, b = Symbol("a"), Symbol("b")
    # a ↔ b inside one expansion pass: the verification round itself runs out of steps
    nf = normalize(_TableEngine({a: b, b: a}), a, None, rounds=1, max_steps=3, record=True)
    assert nf.stopped_by is StopReason.STEPS and not nf.converged


def test_stop_reason_is_structural_and_detail_is_text_only():
    assert StopReason.ROUNDS == "rounds" and StopReason.INNER_ROUNDS == "inner-rounds"
    nf = NormalForm(Symbol("a"), "inner-rounds", 1, 0, detail="anything at all")
    assert nf.stopped_by is StopReason.INNER_ROUNDS and not nf.converged
    assert NormalForm(Symbol("a"), "rounds", 1, 0, detail="inner loop of round 1").stopped_by is StopReason.ROUNDS
    assert not hasattr(NormalForm, "exhausted")  # CR-15: one predicate, `converged`
    with pytest.raises(ValueError):
        NormalForm(Symbol("a"), "nope", 1, 0)


@pytest.mark.parametrize("reason", list(StopReason))
def test_require_is_the_one_policy(reason):
    nf = NormalForm(Symbol("a"), reason, 1, 0)
    if reason.converged:
        assert nf.require("w") is nf
    else:
        with pytest.raises(NormalizationBudgetExceeded) as info:
            nf.require("w")
        err = info.value
        assert isinstance(err, ProofFailure) and isinstance(err, RuntimeError)
        assert err.normal_form is nf and err.residual == Symbol("a")
        assert str(err).startswith("w: normalization stopped by " + reason.value)


# --------------------------------------------------------------------- #
# the policy table: every library helper × every non-converged reason   #
# --------------------------------------------------------------------- #


class _Forever:
    """Rewrites a_k → a_{k+1} without end: a STEPS overrun."""

    definitions = ()

    def expand_once(self, expr):
        if isinstance(expr, Symbol) and expr.name.startswith("a"):
            out = Symbol("a" + str(int(expr.name[1:] or 0) + 1))
            return out, ProofStep(expr, out, rule="grow")
        return expr, None


class _Regrow:
    """A PURE engine whose expansion stops at ``--a_{k+1}`` (it rewrites
    a bare ``a_k`` at the root only); the simplifier strips the double
    negation and the next round fires again: the pipeline never settles
    although every expansion pass does (a ROUNDS overrun)."""

    definitions = ()

    def expand_once(self, expr):
        from jacopy.core.expr import Neg

        if isinstance(expr, Symbol) and expr.name.startswith("a"):
            out = Neg(Neg(Symbol("a" + str(int(expr.name[1:] or 0) + 1))))
            return out, ProofStep(expr, out, rule="regrow")
        return expr, None


def _helpers():
    from jacopy.central.algebroid.theorems import _normalize as algebroid_nf
    from jacopy.packages.generalized.bourbaki_structure import _normalize as bourbaki_nf
    from jacopy.packages.generalized.dialect_bridge import _normalize as dialect_nf
    from jacopy.packages.metric_affine.bianchi import _normalize as bianchi_nf
    from jacopy.packages.poisson.symplectic import _normalized_by as symplectic_nf
    from jacopy.packages.poisson.tilde import _normal_form, normalized_by
    from jacopy.proof.strategies import ExpandAndSimplify

    return {
        "tilde.normalized_by": lambda eng, e: normalized_by(eng, e, None),
        "tilde._normal_form": lambda eng, e: _normal_form(eng, e, None, record=True),
        "symplectic._normalized_by": lambda eng, e: symplectic_nf(eng, e, None),
        "dialect_bridge._normalize": lambda eng, e: dialect_nf(eng, e, None, max_steps=1024),
        "bourbaki_structure._normalize": lambda eng, e: bourbaki_nf(eng, e, None),
        "bourbaki_structure._normalize(record)": lambda eng, e: bourbaki_nf(eng, e, None, record=True),
        "bianchi._normalize": lambda eng, e: bianchi_nf(e, eng, None),
        "algebroid.theorems._normalize": lambda eng, e: algebroid_nf(e, eng, None),
        "ExpandAndSimplify": lambda eng, e: ExpandAndSimplify().prove(e, Integer(0), engine=eng),
    }


@pytest.mark.parametrize("helper", sorted(_helpers()))
@pytest.mark.parametrize("engine", ["forever", "regrow"])
def test_every_library_helper_raises_on_every_overrun(helper, engine):
    eng = _Forever() if engine == "forever" else _Regrow()
    with pytest.raises(NormalizationBudgetExceeded) as info:
        _helpers()[helper](eng, Symbol("a0"))
    assert not info.value.normal_form.converged


def test_axiom_suite_normal_form_uses_the_policy():
    from jacopy.research.axiom_suite import AxiomSuite

    suite = object.__new__(AxiomSuite)
    suite.registry = None
    suite.expand_max_steps = 1024
    for eng in (_Forever(), _Regrow()):
        with pytest.raises(NormalizationBudgetExceeded):
            AxiomSuite._normalize(suite, eng, Symbol("a0"))


_POLICY_MODULE = "jacopy/proof/normalize.py"


def test_no_module_reads_stopped_by_outside_the_policy():
    root = pathlib.Path(jacopy.__file__).parent
    readers = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root.parent).as_posix()
        if rel == _POLICY_MODULE:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr in ("stopped_by", "detail") and isinstance(node.ctx, ast.Load):
                if node.attr == "detail" and not _is_normal_form_read(node):
                    continue
                readers.append(f"{rel}:{node.lineno}")
    assert readers == [], f"decide convergence with NormalForm.require / converged: {readers}"


def test_every_library_normalization_decides_by_the_policy():
    """A library function that calls ``normalize`` either raises through
    ``require`` or decides by ``converged`` itself (no silent use of a
    partial result, CR-1)."""
    root = pathlib.Path(jacopy.__file__).parent
    silent = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root.parent).as_posix()
        if rel == _POLICY_MODULE:
            continue
        for fn in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            calls = any(isinstance(n, ast.Call) and getattr(n.func, "id", None) == "normalize" for n in ast.walk(fn))
            if not calls:
                continue
            if not any(isinstance(n, ast.Attribute) and n.attr in ("require", "converged") for n in ast.walk(fn)):
                silent.append(f"{rel}::{fn.name}")
    assert silent == [], silent


def _is_normal_form_read(node):
    # `.detail` is a common attribute name; only `nf.detail`-style reads of a normal form count
    return isinstance(node.value, ast.Name) and node.value.id in ("nf", "run", "normal_form")


def test_no_library_helper_hand_rolls_an_expansion_loop():
    """CR-9: the custom expand/product-rule/simplify loops moved onto the
    one loop; a `for` / `while` loop that calls `.expand(` or
    `.expand_once(` outside the engine and the contract is a new one."""
    root = pathlib.Path(jacopy.__file__).parent
    allowed = {"jacopy/proof/normalize.py", "jacopy/proof/expansion.py"}
    found = set()
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root.parent).as_posix()
        if rel in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if not isinstance(node, (ast.For, ast.While)):
                    continue
                if any(isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                       and sub.func.attr in ("expand", "expand_once") for sub in ast.walk(node)):
                    found.add(f"{rel}::{fn.name}")
    assert found == _KNOWN_LOOPS, sorted(found)


#: expansion loops that are not normal forms, each reviewed:
#: ``result.prove``'s ``run`` is ONE expansion pass that wraps each local
#: step into a whole-expression step, with its own BUDGET status (a
#: reported budget, never a silent return); ``_prove`` is its enclosing
#: function (ast.walk sees the nested loop from both).
_KNOWN_LOOPS = {"jacopy/proof/result.py::_prove", "jacopy/proof/result.py::run"}


# --------------------------------------------------------------------- #
# J-017 CR-3: the error with real payloads                              #
# --------------------------------------------------------------------- #


def _payload_errors():
    yield NormalizationBudgetExceeded(NormalForm(Integer(3), "rounds", 2, 1), "integer")
    yield NormalizationBudgetExceeded(NormalForm(Rational(1, 3), "steps", 1, 9), "rational")
    yield NormalizationBudgetExceeded(NormalForm(Sum(Symbol("a"), Integer(2)), "inner-rounds", 1, 0), "sum")
    with pytest.raises(NormalizationBudgetExceeded) as info:
        require_normal_form(_Forever(), Symbol("a0"), max_steps=3, record=True, what="recorded")
    yield info.value


def test_budget_error_round_trips_with_real_payloads():
    for err in _payload_errors():
        nf = err.normal_form
        for back in [copy.copy(err), copy.deepcopy(err)] + [
            pickle.loads(pickle.dumps(err, protocol=p)) for p in range(2, pickle.HIGHEST_PROTOCOL + 1)
        ]:
            assert type(back) is NormalizationBudgetExceeded and str(back) == str(err)
            assert back.normal_form == nf and back.normal_form.stopped_by is nf.stopped_by
            assert back.residual == nf.expr
            assert [s.before for s in back.normal_form.chain] == [s.before for s in nf.chain]


def test_a_round_tripped_chain_is_not_evidence():
    from jacopy.proof.step import is_minted

    err = list(_payload_errors())[-1]
    assert err.normal_form.chain
    back = pickle.loads(pickle.dumps(err))
    assert not any(is_minted(s) for s in back.normal_form.chain)
