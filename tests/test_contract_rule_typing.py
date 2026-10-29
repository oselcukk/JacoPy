"""Ratchet R-7 (K-SAG F25-3, F25G2 T1 K-2): every library rule asks THE
positive-typing question, STATICALLY.

The dynamic ratchet (``tests/_positive_typing.py``) only sees the sites the
test corpus happens to fire. This one reads the code: the ``matches`` of every
library ``Definition`` subclass (resolved through its MRO), together with the
methods of the rule that ``matches`` calls on ``self`` (one level), must call
THE typed-site question (``typed_site`` or a helper that asks it), unless the
class is listed below with its reason. A rule written with a bare shape test
(``isinstance`` only) is a failure here, before any test fires it.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import textwrap

import jacopy

#: calls that ARE the typed-site question (or a helper whose body asks it,
#: verified below by :func:`test_the_typed_helpers_ask_typed_site`)
TYPED_CALLS = frozenset({"typed_site", "_typed_site", "_identified_typed"})

_CALLER = ("the CALLER's own stated equation or declaration, matched structurally; the statement is a "
           "recorded requirement (no slot of the library's to type)")
_STRUCTURAL = ("structural algebra true for EVERY value of the slot (a sum / negation / numeral 0, an index "
               "sum or Kronecker delta): it rewrites nothing typed and closes nothing on its own; the gate types "
               "the goal")

#: module.qualname -> reason the class's matches does not ask typed_site
ALLOWED = {
    "jacopy.proof.expansion.ExplicitAssumption": _CALLER,
    "jacopy.proof.theorems.TheoremDefinition": _CALLER,
    "jacopy.packages.poisson.core.PoissonSNDeclaration": _CALLER,
    "jacopy.proof.declarations.DeclaredRule": "an abstract base: no matches of its own (subclasses are judged)",
    "jacopy.proof.expansion.ActOverSumOpDefinition": (
        "the DEFINITION of a sum / multiple of operators, (A + B)(x) = A(x) + B(x): true for every argument"),
    "jacopy.proof.expansion.ScalarConstantContract": (
        "asks its own positive judgments — THE derivation certificate of the operator and THE ℝ-constant test "
        "of the argument (both recorded)"),
    "jacopy.packages.poisson.koszul_jacobi._InstanceOf": (
        "a WRAPPER of another rule: the wrapped rule's own typing decides, it adds no rewrite of its own"),
    "jacopy.central.calculus.bracket_calculus.SlotZeroDefinition": (
        "the multilinear zero of a calculus node: asks THE typed structural zero judgment "
        "(extensionality.multilinear_zero: the other operands typed for their slots); file of lane S3"),
    "jacopy.packages.generalized.exact_locality_projector.ProjectorAbsorbsExactFormsDefinition": (
        "lane S3 item 3 (F25G2 T1 K-3) rewrites its match with THE calculus owner test; the typed-site "
        "question joins that change (lead hand-over) — listed until the merge"),
    "jacopy.central.algebroid.rules.OwnerResolutionDefinition": (
        "a BARE-NAME node has no identity and so no type by design (decision D4); the rule resolves it to its "
        "owner's node only when THE typing types the RESOLVED node (resolve_bare_name: kind_of(...).known)"),
    "jacopy.central.calculus.indexed_rules.KroneckerContractionDefinition": _STRUCTURAL,
    "jacopy.central.calculus.indexed_rules.IndexedSumLinearityDefinition": _STRUCTURAL,
    "jacopy.central.calculus.slot_rules.TrivialZeroSumDefinition": _STRUCTURAL,
    "jacopy.central.calculus.slot_rules.WedgeZeroNegDefinition": _STRUCTURAL,
    "jacopy.packages.generalized.courant_axioms.DNumericHomogeneityDeclaration": _STRUCTURAL,
    "jacopy.packages.metric_affine.component_workflow.ConcreteDeltaDefinition": _STRUCTURAL,
    "jacopy.packages.metric_affine.component_workflow.IndexedSumUnrollDefinition": _STRUCTURAL,
}


def _library_rules():
    from jacopy.proof.expansion import Definition

    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        try:
            importlib.import_module(m.name)
        except Exception:  # noqa: BLE001 - optional modules (oracle extras) are not rules
            continue
    seen, out = set(), []
    stack = [Definition]
    while stack:
        c = stack.pop()
        for s in c.__subclasses__():
            if s in seen:
                continue
            seen.add(s)
            stack.append(s)
            if s.__module__.startswith("jacopy."):
                out.append(s)
    return out


def _method_source(cls, name):
    for k in cls.__mro__:
        if name in k.__dict__:
            fn = k.__dict__[name]
            fn = getattr(fn, "__func__", fn)
            try:
                return textwrap.dedent(inspect.getsource(fn))
            except (OSError, TypeError):
                return None
    return None


def _calls(src):
    names, self_calls = set(), set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                names.add(f.id)
            elif isinstance(f, ast.Attribute):
                names.add(f.attr)
                if isinstance(f.value, ast.Name) and f.value.id == "self":
                    self_calls.add(f.attr)
    return names, self_calls


def asks_typed_site(cls) -> bool:
    """Does ``cls.matches`` (or a ``self.`` method it calls, one level) call
    THE typed-site question?"""
    src = _method_source(cls, "matches")
    if src is None:
        return False
    names, self_calls = _calls(src)
    if names & TYPED_CALLS:
        return True
    for m in self_calls - {"matches"}:
        sub = _method_source(cls, m)
        if sub is not None and _calls(sub)[0] & TYPED_CALLS:
            return True
    return False


def _qual(c):
    return f"{c.__module__}.{c.__qualname__}"


def test_every_library_rule_asks_typed_site_or_is_listed():
    blind = sorted(_qual(c) for c in _library_rules() if _qual(c) not in ALLOWED and not asks_typed_site(c))
    assert not blind, f"rules whose matches never asks typed_site (R-7): {blind}"


def test_every_allowance_names_a_rule_that_still_needs_it():
    rules = {_qual(c): c for c in _library_rules()}
    for q, reason in ALLOWED.items():
        assert q in rules, f"listed class does not exist: {q}"
        assert isinstance(reason, str) and len(reason) > 30, q
        assert not asks_typed_site(rules[q]), f"{q} asks typed_site now: drop it from ALLOWED (two-way ratchet)"


def test_the_typed_helpers_ask_typed_site():
    # the helpers counted as THE question really ask it
    from jacopy.central.algebroid import declarations, rules

    for mod, name in ((declarations, "_typed_site"), (rules, "_identified_typed")):
        fn = getattr(mod, name)
        assert "typed_site" in _calls(textwrap.dedent(inspect.getsource(fn)))[0], (mod, name)


def test_wrong_fix_a_shape_only_rule_is_caught():
    from jacopy.proof.expansion import Definition

    class ShapeOnly(Definition):
        name = "synthetic"

        def matches(self, expr):
            return isinstance(expr, int)

        def rewrite(self, expr):  # pragma: no cover - never fired
            return expr

    class Typed(Definition):
        name = "synthetic typed"

        def matches(self, expr):
            return self._shape(expr)

        def _shape(self, expr):
            from jacopy.proof.kernel.extensionality import typed_site

            return typed_site(expr)

        def rewrite(self, expr):  # pragma: no cover
            return expr

    assert not asks_typed_site(ShapeOnly)
    assert asks_typed_site(Typed)


def test_the_gate_round_rules_ask_typed_site():
    # F25G2 T2a K-1 / T1 K-2: the three rules that fired on E-section sites
    from jacopy.central.calculus.tensor_calculus import TensorCovariantEvalDefinition
    from jacopy.central.objects.multivector_interior import MultivectorInteriorDecomposableDefinition
    from jacopy.central.tangent.cartan_rules import LieIotaCommutatorDefinition

    for c in (TensorCovariantEvalDefinition, MultivectorInteriorDecomposableDefinition, LieIotaCommutatorDefinition):
        assert asks_typed_site(c), c
