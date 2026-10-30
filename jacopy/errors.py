"""
The JacoPy error hierarchy (one root, one reconstruction contract).

Every exception CLASS the library defines derives from :class:`JacoPyError`
(enforced by an inventory test), and the contract modules
(``jacopy.errors``, ``core.{fields,fresh,binding,order}``,
``central.objects.{operand,probe}``, ``proof.{declarations,validity}``,
``proof.kernel``) raise ONLY such classes — misuse of an argument is a
:class:`JacoPyTypeError` / :class:`JacoPyValueError`, still a
``TypeError`` / ``ValueError`` for callers (an AST test enforces it).
The older modules still raise some builtins; they move onto the root
with their J-502 migration. The root inherits the RECONSTRUCTION contract of
:class:`ReconstructibleError`: an instance survives ``pickle`` (every
protocol), ``copy.copy`` and ``copy.deepcopy`` with its type, its
``args``, its ``str()`` and its attribute payload intact — whatever
signature the subclass's ``__init__`` has. The stdlib default
(``cls(*self.args)`` followed by a ``__dict__`` update) re-runs
``__init__`` with the formatted message as its first argument and
silently corrupts, or crashes on, any exception whose constructor
does not take its own ``args`` back (the J-017 CR-3 failure mode).
Here ``__init__`` is never re-run: the instance is rebuilt from its
``args`` and its ``__dict__`` directly.

Branches (each class doubles as the matching builtin where existing
callers catch the builtin, so moving a class into the hierarchy never
changes what an ``except ValueError`` / ``except TypeError`` sees):

* :class:`ProofFailure` — a proof could not be closed or was refused.

  * :class:`MissingDeclarationError` — a rule, prover or engine needs
    a declaration the owning STRUCTURE does not carry (declarations
    live on the structure object only: ``declare=(...)`` /
    ``with_declarations``; there is no call-site switch).

* :class:`OperandTypeError` (``TypeError``) — an operand of the wrong
  type / bundle / role.

  * :class:`ForeignOperandError` — an operand that is not a section of
    the structure it is handed to (another bundle, a TM vector field
    for E ≠ TM, a form, a function, an untypable expression).
  * :class:`NonGenericProbeError` (also ``ValueError``) — a "generic"
    probe that is not generic: a constant, a composite, a symbol that
    occurs in the claim, a symbol the registry says more about.

* :class:`ContractViolationError` (``ValueError``) — a construction
  that contradicts a structural contract.

  * :class:`MultiEvalSlotError` — slot kinds contradicting the head,
    alternation over mixed slots.
  * :class:`ConflictingDeclarationError` — two declarations on one
    expression (or a declaration and the expression's own typing) that
    contradict each other.

    * :class:`ConflictingSlotDeclarationError` (also
      :class:`MultiEvalSlotError`) — slot-symmetry declarations of one
      head whose combined group makes the map zero (``Symmetric`` with
      ``Antisymmetric``, a form with a symmetric ``SlotSymmetries``, …).
  * :class:`BinderCaptureError` — a binder rename / substitution that
    would capture a free variable.
  * :class:`AmbiguousOwnerError` — two different structures share one
    tree-visible identity where the tree cannot tell them apart.
  * :class:`UnknownDeclarationError` — a declaration key outside the
    structure's vocabulary.
  * :class:`ScalarContractError` — a declaration contradicting the
    Scalar contract.
  * :class:`PayloadSubstitutionError` — a payload wildcard that cannot
    be filled.

* :class:`ProofCheckError` (``ValueError``) — the independent checker
  (or the citation gate) rejected a record.

  * :class:`HandBuiltStepError` — a step no library producer made.
  * :class:`BrokenDerivationError` — an inference whose conclusion does
    not follow from its premises.
  * :class:`RuleReapplicationError` — a re-applied rule does not
    reproduce the recorded step.
  * :class:`InvalidCitationContextError` — a citation outside the
    theorem's validity / ownership context.
  * :class:`LegacyTheoremError` — a record with unverified requirements
    used where only a verified theorem is accepted.

Classes whose payload type lives in a higher layer (the normal form
of :class:`~jacopy.proof.normalize.NormalizationBudgetExceeded`, the
oracle's reports) stay in their modules and derive from this root.

The module imports nothing from :mod:`jacopy` — it is the leaf every
layer (core included) may import.

What the library defends (and what it does not) is stated in
``docs/explanation/trust-model.md`` ("What is and is not defended"):
the public API is in scope; modifying library internals voids all
guarantees.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple


#: Fields builtin exception bases keep outside ``__dict__`` / ``args``.
_BUILTIN_FIELDS = ("name", "obj")


def _slot_names(cls: type):
    for klass in cls.__mro__:
        slots = klass.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name not in ("__dict__", "__weakref__"):
                yield name


def _restore(cls: type, args: Tuple[Any, ...], state: Dict[str, Any], slots: Dict[str, Any] = None) -> BaseException:
    """Rebuild an exception WITHOUT calling ``cls.__init__`` (the
    reconstruction contract of :class:`ReconstructibleError`)."""
    obj = cls.__new__(cls, *args)
    BaseException.__init__(obj, *args)
    if state:
        obj.__dict__.update(state)
    for name, value in (slots or {}).items():
        try:
            object.__setattr__(obj, name, value)
        except AttributeError:
            setattr(obj, name, value)
    return obj


class ReconstructibleError(Exception):
    """Base carrying the reconstruction contract (module docstring).

    ``__reduce__`` returns ``(_restore, (type(self), self.args,
    self.__dict__))``: ``pickle``, ``copy.copy`` and ``copy.deepcopy``
    all go through it, and none re-runs the subclass's ``__init__``.
    ``__cause__`` / ``__context__`` / ``__traceback__`` are NOT carried
    (the stdlib semantics: an exception's chain is a property of the
    raise site, not of the value). Payload attributes are carried by
    value; a payload that does not itself pickle makes the exception
    unpicklable (honestly — never a silently truncated copy). A
    subclass's ``__slots__`` payload is carried like its ``__dict__``."""

    def __reduce__(self):
        slots = {}
        for name in _slot_names(type(self)):
            try:
                slots[name] = object.__getattribute__(self, name)
            except AttributeError:
                continue  # an unset slot stays unset
        for name in _BUILTIN_FIELDS if isinstance(self, AttributeError) else ():  # AttributeError.name / .obj (C-level)
            if name not in slots and name not in self.__dict__:
                try:
                    slots[name] = getattr(self, name)
                except AttributeError:
                    continue
        return (_restore, (type(self), self.args, dict(self.__dict__), slots))


class JacoPyError(ReconstructibleError):
    """Root of every exception the library raises."""


class JacoPyTypeError(JacoPyError, TypeError):
    """An argument of the wrong type (misuse of an API)."""


class JacoPyValueError(JacoPyError, ValueError):
    """An argument of the right type but an invalid value."""


class JacoPyAttributeError(JacoPyError, AttributeError):
    """Writing to an immutable library object."""


# --------------------------------------------------------------------- #
# Proof branch                                                          #
# --------------------------------------------------------------------- #


class ProofFailure(JacoPyError):
    """Raised when a strategy cannot close the gap between two expressions.

    The exception message includes the surviving residual, which is
    usually enough to diagnose whether the mismatch is genuine or
    whether a missing grading declaration / definition prevented the
    strategy from closing.

    When the raising strategy has a residual on hand, it may attach a
    :class:`~jacopy.proof.diagnostics.DiagnosticReport` as the
    ``report`` kwarg; callers read ``exc.report`` for structural hints
    about which rewrite stalled. ``residual`` is the surviving
    obstruction as an Expr (machine-readable, so repair loops can
    inspect its shape instead of parsing the message).
    """

    def __init__(self, message: str, *, report: Any = None, residual: Any = None) -> None:
        super().__init__(message)
        self.report = report
        self.residual = residual

    def __str__(self) -> str:
        base = super().__str__()
        report = getattr(self, "report", None)
        if report is None or not report:
            return base
        return f"{base}\n\n{report.format()}"


class MissingDeclarationError(ProofFailure):
    """A rule, prover or engine needs declarations its owning structure
    does not carry. ``owner`` is the structure, ``missing`` the missing
    declaration keys (in the order asked for), ``what`` the consumer
    (a theorem / rule / engine name)."""

    def __init__(self, message: str, *, owner: Any = None, missing: Tuple[Any, ...] = (), what: str = "") -> None:
        super().__init__(message)
        self.owner = owner
        self.missing = tuple(missing)
        self.what = what


# --------------------------------------------------------------------- #
# Operand branch                                                        #
# --------------------------------------------------------------------- #


class OperandTypeError(JacoPyTypeError):
    """An operand of the wrong type, bundle or role."""


class ForeignOperandError(OperandTypeError):
    """An operand that is not a section of the structure it is handed
    to. ``verdict`` is ``"invalid"`` (known to be foreign) or
    ``"unknown"`` (not typable — refused by default)."""

    def __init__(self, message: str, *, operand: Any = None, role: str = "", verdict: str = "invalid") -> None:
        super().__init__(message)
        self.operand = operand
        self.role = role
        self.verdict = verdict


class NonGenericProbeError(OperandTypeError, ValueError):
    """A probe offered as GENERIC (a function or section the proof may
    strip with extensionality / non-degeneracy) that is not: not an
    atom, a constant, of the wrong kind, occurring in the claim, or
    carrying registry facts beyond its type. ``reasons`` lists every
    failed condition."""

    def __init__(self, message: str, *, probe: Any = None, reasons: Tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.probe = probe
        self.reasons = tuple(reasons)


# --------------------------------------------------------------------- #
# Structural-contract branch                                            #
# --------------------------------------------------------------------- #


class ContractViolationError(JacoPyValueError):
    """A construction that contradicts a structural contract."""


class UngradedFactorError(JacoPyValueError):
    """A product factor with no grading (neither ``Scalar`` nor
    ``Graded``, no degree the degree law can read): the graded-commutative
    sort cannot place it. A normalizer leaves such a product in its
    written order; :func:`jacopy.algorithms.sort_product.sort_product`
    called directly raises it."""


class ExpansionBudgetExceeded(ProofFailure, RuntimeError):
    """:meth:`~jacopy.proof.expansion.ExpansionEngine.expand` did not reach a
    fixpoint within its step budget (a long proof or a cyclic definition).
    A budget, not a verdict: the proof entry reports ``BUDGET``, and the
    engine boundary never swallows it as a rule that raised. A
    :class:`ProofFailure` (like ``NormalizationBudgetExceeded``) and still a
    ``RuntimeError``, as before."""


class ExpressionDepthError(JacoPyError, RecursionError):
    """An expression nested too deeply for a recursive algorithm
    (:func:`jacopy.algorithms.simplify.simplify`) to traverse within
    Python's recursion limit. A resource limit of the implementation, never
    a mathematical verdict: nothing about the expression is decided. Still a
    ``RecursionError`` (an ``except RecursionError`` sees it, as before); the
    proof entries report such a goal ``RESIDUAL`` (THE engine boundary)."""


class MultiEvalSlotError(ContractViolationError):
    """Slot kinds contradicting the evaluated head, or alternation
    requested over slots of different kinds."""


class ConflictingDeclarationError(ContractViolationError):
    """Two declarations on one expression contradict each other, or a
    declaration contradicts the expression's own typing (a compound node
    declared ``Graded(1)`` that its operands type as a function). The
    engine never reads one of the two silently: a goal that needs them
    stays open on this named contradiction."""


class ConflictingSlotDeclarationError(ConflictingDeclarationError, MultiEvalSlotError):
    """The slot-symmetry declarations of one evaluated head (with its
    alternation by class or typing) generate a group containing the
    identity with sign −1: together they say the map is zero, although
    none of them says so alone."""


class BinderCaptureError(ContractViolationError):
    """A binder rename or substitution that would capture a free
    variable (``Σ_i (i·j).with_dummy(j)``)."""


class AmbiguousOwnerError(ContractViolationError):
    """Two different structures share one tree-visible name in a place
    where the tree cannot tell them apart (an engine, a scope, a
    citation)."""


class UnknownDeclarationError(ContractViolationError):
    """A declaration key outside the vocabulary of the structure it is
    asked of (a typo can never silently license nothing)."""


class ScalarContractError(ContractViolationError):
    """A DECLARATION contradicts the :class:`~jacopy.core.properties.Scalar`
    contract (a Scalar is an ℝ-constant): an expression whose EFFECTIVE
    registry answers are ``Scalar`` together with ``Graded(k ≠ 0)``,
    ``NonCommuting`` or ``AntiCommuting`` (refused by the registry on
    every declaration path — exact, class, predicate, retract —
    order-independently)."""


class PayloadSubstitutionError(ContractViolationError):
    """A payload wildcard cannot be filled (unbound, or no handler)."""


# --------------------------------------------------------------------- #
# Checker / citation branch                                             #
# --------------------------------------------------------------------- #


class ProofCheckError(JacoPyValueError):
    """The independent checker (or the citation gate) rejected a record."""


class HandBuiltStepError(ProofCheckError):
    """A proof step no library producer made (unminted, ``before ≠
    after``) where only checked derivations are accepted."""


class BrokenDerivationError(ProofCheckError):
    """An inference node whose conclusion does not follow from its
    premises under the inference rule's own checker."""


class RuleReapplicationError(ProofCheckError):
    """A recorded engine step that the re-applied rule does not
    reproduce."""


class InvalidCitationContextError(ProofCheckError):
    """A citation outside the cited theorem's validity or ownership
    context."""


class LegacyTheoremError(ProofCheckError):
    """A record with unverified requirements was used where only a
    verified theorem is accepted (automatic citation, a TheoremBook)."""


__all__ = [
    "AmbiguousOwnerError",
    "BinderCaptureError",
    "BrokenDerivationError",
    "ConflictingDeclarationError",
    "ConflictingSlotDeclarationError",
    "ContractViolationError",
    "ForeignOperandError",
    "HandBuiltStepError",
    "InvalidCitationContextError",
    "JacoPyAttributeError",
    "JacoPyError",
    "JacoPyTypeError",
    "JacoPyValueError",
    "LegacyTheoremError",
    "MissingDeclarationError",
    "MultiEvalSlotError",
    "NonGenericProbeError",
    "OperandTypeError",
    "PayloadSubstitutionError",
    "ProofCheckError",
    "ProofFailure",
    "ReconstructibleError",
    "RuleReapplicationError",
    "ScalarContractError",
    "UngradedFactorError",
    "ExpansionBudgetExceeded",
    "ExpressionDepthError",
    "UnknownDeclarationError",
]
