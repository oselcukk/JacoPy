"""Contract: the error hierarchy (jacopy.errors).

Every exception class defined anywhere in the package is collected
AUTOMATICALLY (no hand list): each must derive from ``JacoPyError`` (save
the reasoned exceptions of :data:`OUTSIDE_JACOPYERROR`) and
survive pickle (every protocol), copy and deepcopy with type, args,
str() and payload intact. A class with no sample below fails the
inventory test, so a new exception cannot skip the contract."""

from __future__ import annotations

import concurrent.futures
import copy
import importlib
import multiprocessing
import pickle
import pkgutil

import pytest

pytest.importorskip("sympy")  # this module exercises jacopy.oracle (the optional "oracle" extra)

import jacopy
import jacopy.errors as E
from jacopy.core.expr import Symbol

x = Symbol("x")

#: the exception classes that are deliberately NOT a ``JacoPyError`` (``module.qualname``), each with its reason
OUTSIDE_JACOPYERROR = {
    # shadow mode's diagnostic of the pass memo (K-SAG F26 I3 correction 1, item 2): a BaseException of its own so
    # that no engine boundary catching an Exception swallows it, and not SystemExit (a thread would end silently,
    # and it would be confused with the caller's sys.exit())
    "jacopy.proof.empty_memo.ShadowMismatch",
}


def _all_exception_classes():
    pytest.importorskip("sympy")  # the oracle modules are part of the inventory
    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        importlib.import_module(m.name)
    seen, out = set(), []

    def walk(c):
        for s in c.__subclasses__():
            if s in seen:
                continue
            seen.add(s)
            # warning categories are not raised errors; they stay outside
            if s.__module__.startswith("jacopy.") and not issubclass(s, Warning):
                out.append(s)
            walk(s)

    walk(BaseException)
    return out


def _normal_form():
    from jacopy.proof.normalize import NormalForm

    return NormalForm(expr=x, stopped_by="rounds", rounds=3, steps=7)


def _samples():
    from jacopy.oracle.hook import OracleAmbiguity, OracleDisagreement
    from jacopy.oracle.models.tangent import OracleSelfCheckError
    from jacopy.oracle.values import Budget, DomainError, Unsupported
    from jacopy.proof.empty_memo import ShadowMismatch
    from jacopy.proof.normalize import NormalizationBudgetExceeded

    return {
        E.ReconstructibleError: lambda: E.ReconstructibleError("m"),
        E.JacoPyError: lambda: E.JacoPyError("m"),
        E.JacoPyTypeError: lambda: E.JacoPyTypeError("t"),
        E.JacoPyValueError: lambda: E.JacoPyValueError("v"),
        E.JacoPyAttributeError: lambda: E.JacoPyAttributeError("a"),
        E.ProofFailure: lambda: E.ProofFailure("no proof", residual=x),
        E.MissingDeclarationError: lambda: E.MissingDeclarationError("missing", owner="S", missing=("a", "b"), what="T"),
        E.OperandTypeError: lambda: E.OperandTypeError("bad"),
        E.ForeignOperandError: lambda: E.ForeignOperandError("foreign", operand=x, role="u", verdict="unknown"),
        E.NonGenericProbeError: lambda: E.NonGenericProbeError("not generic", probe=x, reasons=("a numeral",)),
        E.ContractViolationError: lambda: E.ContractViolationError("c"),
        E.MultiEvalSlotError: lambda: E.MultiEvalSlotError("slots"),
        E.ConflictingDeclarationError: lambda: E.ConflictingDeclarationError("declarations"),
        E.ConflictingSlotDeclarationError: lambda: E.ConflictingSlotDeclarationError("slot declarations"),
        E.ExpansionBudgetExceeded: lambda: E.ExpansionBudgetExceeded("budget"),
        E.ExpressionDepthError: lambda: E.ExpressionDepthError("too deep"),
        E.BinderCaptureError: lambda: E.BinderCaptureError("capture"),
        E.AmbiguousOwnerError: lambda: E.AmbiguousOwnerError("ambiguous"),
        E.UnknownDeclarationError: lambda: E.UnknownDeclarationError("unknown"),
        E.ScalarContractError: lambda: E.ScalarContractError("scalar"),
        E.UngradedFactorError: lambda: E.UngradedFactorError("ungraded"),
        E.PayloadSubstitutionError: lambda: E.PayloadSubstitutionError("payload"),
        E.ProofCheckError: lambda: E.ProofCheckError("check"),
        E.HandBuiltStepError: lambda: E.HandBuiltStepError("hand"),
        E.BrokenDerivationError: lambda: E.BrokenDerivationError("broken"),
        E.RuleReapplicationError: lambda: E.RuleReapplicationError("reapply"),
        E.InvalidCitationContextError: lambda: E.InvalidCitationContextError("context"),
        E.LegacyTheoremError: lambda: E.LegacyTheoremError("legacy"),
        NormalizationBudgetExceeded: lambda: NormalizationBudgetExceeded(_normal_form(), "what"),
        Unsupported: lambda: Unsupported("Node", (0, 1), "detail"),
        DomainError: lambda: DomainError("Interior", (1,), "on a vector"),
        Budget: lambda: Budget("time"),
        OracleDisagreement: lambda: OracleDisagreement("report text"),
        OracleAmbiguity: lambda: OracleAmbiguity("report text"),
        OracleSelfCheckError: lambda: OracleSelfCheckError("bad model"),
        ShadowMismatch: lambda: ShadowMismatch("empty-memo shadow mismatch: ['rule event'] at x"),
    }


def _has_expr(v):
    from jacopy.core.expr import Expr
    from jacopy.proof.normalize import NormalForm

    return isinstance(v, (Expr, NormalForm))


def _same(a, b):
    assert type(a) is type(b)
    assert a.args == b.args
    assert str(a) == str(b)
    assert a.__dict__.keys() == b.__dict__.keys()
    for k in a.__dict__:
        assert a.__dict__[k] == b.__dict__[k], k


def test_every_exception_class_is_in_the_hierarchy_and_sampled():
    classes = _all_exception_classes()
    assert classes, "inventory is empty: the walk is broken"
    outside = sorted(c.__qualname__ for c in classes if not issubclass(c, E.JacoPyError) and c is not E.ReconstructibleError
                     and f"{c.__module__}.{c.__qualname__}" not in OUTSIDE_JACOPYERROR)
    assert not outside, f"exception classes outside JacoPyError: {outside}"
    missing = sorted(f"{c.__module__}.{c.__qualname__}" for c in classes if c not in _samples())
    assert not missing, f"add a reconstruction sample for: {missing}"


@pytest.mark.parametrize("cls", sorted(_samples(), key=lambda c: c.__qualname__), ids=lambda c: c.__qualname__)
def test_round_trip(cls):
    exc = _samples()[cls]()
    assert type(exc) is cls
    # Expr payloads are __slots__ objects: protocols 0/1 cannot carry
    # them (the Python limit for slotted classes), every later one must
    lowest = 2 if any(_has_expr(v) for v in exc.__dict__.values()) else 0
    for proto in range(lowest, pickle.HIGHEST_PROTOCOL + 1):
        _same(exc, pickle.loads(pickle.dumps(exc, protocol=proto)))
    _same(exc, copy.copy(exc))
    _same(exc, copy.deepcopy(exc))


def test_builtin_compatibility_is_kept():
    # moving a class into the hierarchy never changes what an `except` sees
    assert issubclass(E.AmbiguousOwnerError, ValueError)
    assert issubclass(E.LegacyTheoremError, ValueError)
    assert issubclass(E.ScalarContractError, ValueError)
    assert issubclass(E.PayloadSubstitutionError, ValueError)
    assert issubclass(E.ForeignOperandError, TypeError)
    assert issubclass(E.NonGenericProbeError, TypeError) and issubclass(E.NonGenericProbeError, ValueError)
    assert issubclass(E.MissingDeclarationError, E.ProofFailure)
    from jacopy.proof.normalize import NormalizationBudgetExceeded

    assert issubclass(NormalizationBudgetExceeded, RuntimeError)
    assert issubclass(E.ExpressionDepthError, RecursionError)


def test_the_old_import_paths_are_the_same_classes():
    from jacopy.core.properties import ScalarContractError
    from jacopy.core.wildcards import PayloadSubstitutionError
    from jacopy.proof import ProofFailure
    from jacopy.proof.ownership import AmbiguousOwnerError
    from jacopy.proof.strategies import ProofFailure as PF2
    from jacopy.proof.theorems import LegacyTheoremError

    assert ProofFailure is PF2 is E.ProofFailure
    assert AmbiguousOwnerError is E.AmbiguousOwnerError
    assert LegacyTheoremError is E.LegacyTheoremError
    assert ScalarContractError is E.ScalarContractError
    assert PayloadSubstitutionError is E.PayloadSubstitutionError


_CALLS = []


class _Weird(E.JacoPyError):
    def __init__(self, a, b, *, c):
        _CALLS.append((a, b, c))
        super().__init__(f"{a}/{b}/{c}")
        self.payload = (a, b, c)


def test_init_is_never_rerun_on_reconstruction():
    w = _Weird(1, 2, c=3)
    _CALLS.clear()
    for back in (pickle.loads(pickle.dumps(w)), copy.copy(w), copy.deepcopy(w)):
        assert type(back) is _Weird and str(back) == "1/2/3" and back.payload == (1, 2, 3)
    assert _CALLS == []


def test_subclass_extra_fields_and_chain_semantics():
    class WithField(E.ProofFailure):
        pass

    e = WithField("m", residual=x)
    e.extra = {"k": (1, 2)}
    try:
        raise e from ValueError("cause")
    except WithField as caught:
        back = copy.deepcopy(caught)
    assert back.extra == {"k": (1, 2)} and back.residual == x
    # the chain belongs to the raise site, not to the value (stdlib semantics)
    assert back.__cause__ is None


def test_unpicklable_payload_fails_loudly_not_silently():
    e = E.ProofFailure("m", residual=lambda: 0)
    with pytest.raises(Exception):
        pickle.dumps(e)


def _raise_budget():
    from jacopy.proof.normalize import NormalForm, NormalizationBudgetExceeded

    raise NormalizationBudgetExceeded(NormalForm(expr=Symbol("y"), stopped_by="rounds", rounds=1, steps=2), "pool")


def test_budget_error_crosses_a_process_pool():
    ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        fut = pool.submit(_raise_budget)
        with pytest.raises(Exception) as info:
            fut.result(timeout=120)
    from jacopy.proof.normalize import NormalizationBudgetExceeded

    assert type(info.value) is NormalizationBudgetExceeded
    assert info.value.normal_form.stopped_by == "rounds"
    assert info.value.normal_form.expr == Symbol("y")


def test_a_copied_chain_is_not_minted_evidence():
    from jacopy.proof.normalize import NormalForm, NormalizationBudgetExceeded
    from jacopy.proof.step import ProofStep, _mint, is_minted

    step = _mint(ProofStep(x, Symbol("y"), "r"))
    assert is_minted(step)
    exc = NormalizationBudgetExceeded(NormalForm(expr=x, stopped_by="rounds", rounds=1, steps=1, chain=(step,)))
    back = copy.deepcopy(exc)
    assert back.normal_form.chain[0].before == x
    assert not is_minted(back.normal_form.chain[0])
