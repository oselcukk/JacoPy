"""Contract: CLASS-level closures for the gate-2 round-2 review
(audit 2026-10-17 K-SAG, F-review-2.md). Each section closes a whole
family of holes and proves it with a general test (inventory, AST scan
or sampling), not only the reported instance."""

from __future__ import annotations

import ast
import collections
import dataclasses
import pathlib
import types
import typing

import pytest

from jacopy.errors import JacoPyAttributeError

import jacopy
import jacopy.errors as E
from jacopy.algebra.derivation import Act, Derivation
from jacopy.brackets.base import BracketApply
from jacopy.brackets.derived import DerivedBracket
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, Form, PVector, forms, vector_fields
from jacopy.central.objects.bundle import TM, TangentBundle
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.multivector_interior import MultivectorInterior
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.schouten import SN
from jacopy.core.binding import substitute
from jacopy.core.expr import Atom, Integer, Symbol
from jacopy.core.fields import check_node, key_exprs
from jacopy.core.fresh import names_in
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.order import structural_key
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.errors import JacoPyTypeError, MissingDeclarationError, PayloadSubstitutionError
from jacopy.proof.declarations import DeclaredRule, DeclaringStructure, assert_fire_licensed, declares
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.kernel.extensionality import (
    derivation_table,
    generic_pairing_factor_cancel_conditions,
    generic_pairing_factor_cancel_licences,
    is_derivation_operator,
    is_library_class,
    non_derivation_table,
    polynomial_in,
    require_generic_section,
)
from jacopy.proof.kernel import record as R
from jacopy.proof.validity import EmptyDomain, generators_validity

sp = pytest.importorskip("sympy")

X, Y = vector_fields("X Y")
x, y = Symbol("x"), Symbol("y")
TARGET = Symbol("t_r2")
bare = algebroid("E", Bundle("E"))
decl = bare.with_declarations("courant-invariance")



def _unsealed(rule, owner):
    """The same rule's state in an object that did NOT go through its
    class's constructor (no sealed licence owner) — the only way left to
    hold an unlicensed declared rule now that the owner is sealed."""
    new = object.__new__(type(rule))
    vars(new).update(vars(rule))
    vars(new)["owner"] = owner
    return new

class Inv(DeclaredRule):
    licence = "courant-invariance"
    name = "[C5] round 2"
    anchor = None

    def __init__(self, owner):
        self.owner = owner

    def matches(self, expr):
        return expr == TARGET

    def rewrite(self, expr):
        return Integer(0)


# ===================================================================== #
# 1. Firing gate: every path, every wrapper, effective role             #
# ===================================================================== #


def test_wrapped_rule_is_gated_through_its_wrapper():
    from jacopy.packages.poisson.koszul_jacobi import _InstanceOf

    inner = Inv(decl)
    eng = ExpansionEngine([_InstanceOf(inner, TARGET)])
    assert eng.expand_once(TARGET)[1] is not None
    with pytest.raises(JacoPyAttributeError):
        inner.owner = bare  # sealed at construction (review S-18), also under a wrapper
    with pytest.raises(MissingDeclarationError):
        ExpansionEngine([_InstanceOf(_unsealed(inner, bare), TARGET)]).expand_once(TARGET)
    forged = object.__new__(Inv)  # never licensed
    forged.owner = bare
    with pytest.raises(MissingDeclarationError):
        ExpansionEngine([_InstanceOf(forged, TARGET)]).expand_once(TARGET)


def test_rewrite_itself_is_gated_whoever_calls_it():
    rule = Inv(decl)
    assert rule.rewrite(TARGET) == Integer(0)
    with pytest.raises(MissingDeclarationError):
        _unsealed(rule, bare).rewrite(TARGET)  # a direct call, outside every engine


def test_the_gate_reads_the_effective_instance_role():
    # a LIBRARY class whose instance claims role "assumption" and is not on the migration list
    from jacopy.core.trust import rule_role
    from jacopy.proof.expansion import ActOverSumOpDefinition

    rogue = ActOverSumOpDefinition()  # a verified library class
    with pytest.raises(E.JacoPyAttributeError):
        rogue.role = "assumption"  # roles are sealed after construction (round 4, S-13)
    assert rule_role(rogue) == "definition"
    # a CALLER's rule is the caller's assumption (recorded as such), not refused
    user = type("Mine", (Definition,), {"name": "mine", "matches": lambda s, e: False, "rewrite": lambda s, e: e})()
    assert rule_role(user) == "assumption"  # a caller's rule is always the caller's assumption
    assert_fire_licensed(user)


def test_licence_is_fixed_at_class_creation():
    class KeyMixin:
        @property
        def licence_key(self):
            return "anchor-morphism"

    with pytest.raises(JacoPyTypeError):

        class ViaMixin(KeyMixin, Inv):  # override earlier in the MRO
            pass

    for attr, val in (("licence", "anchor-morphism"), ("licence_key", "anchor-morphism"), ("licence_args", lambda s: ())):
        with pytest.raises(E.JacoPyAttributeError):
            setattr(Inv, attr, val)
    rule = Inv(decl)
    with pytest.raises(AttributeError):
        rule.licence_key = "anchor-morphism"


def test_duck_typed_owners_are_refused_and_registered_ones_accepted():
    ns = types.SimpleNamespace(name="E", declarations=frozenset({"courant-invariance"}))
    with pytest.raises(JacoPyTypeError):
        Inv(ns)

    class Mine:
        name = "M"
        declarations = frozenset({"courant-invariance"})

    with pytest.raises(JacoPyTypeError):
        Inv(Mine())
    DeclaringStructure.register(Mine)
    assert Inv(Mine()).owner is not None


#: Direct ``rule.rewrite(...)`` call sites outside the engine's firing
#: gate (migration list: each moves to the engine / kernel ``instantiate``
#: in its lane; a DeclaredRule's rewrite is gated anyway).
DIRECT_REWRITE_SITES = {
    ("packages/generalized/r_twisted.py", "prove_r_twisted_jacobi"),  # C / E3
    ("packages/poisson/koszul_jacobi.py", "_InstanceOf.rewrite"),  # D (delegating wrapper)
    ("proof/expansion.py", "ExpansionEngine._firings"),  # THE gate (J-015: _fire is its first firing)
    ("proof/expansion.py", "_alpha_invariant"),  # THE gate's capture check (lane B gate 2 S-1)
}


def test_direct_rewrite_calls_are_only_the_listed_sites():
    root = pathlib.Path(jacopy.__file__).parent
    found = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))

        def visit(node, stack):
            for ch in ast.iter_child_nodes(node):
                st = stack + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else stack
                if isinstance(ch, ast.Call) and isinstance(ch.func, ast.Attribute) and ch.func.attr == "rewrite":
                    v = ch.func.value
                    if not (isinstance(v, ast.Name) and v.id in ("self", "StepResult")):
                        found.add((str(path.relative_to(root)), ".".join(stack)))
                visit(ch, st)

        visit(tree, [])
    assert found == DIRECT_REWRITE_SITES, (sorted(found - DIRECT_REWRITE_SITES), sorted(DIRECT_REWRITE_SITES - found))


# ===================================================================== #
# 2. Derivation decision: an explicit table, checked by sampling        #
# ===================================================================== #


def _library_derivation_classes():
    import importlib
    import pkgutil

    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        importlib.import_module(m.name)
    seen, out = set(), []

    def walk(c):
        for s in c.__subclasses__():
            if s not in seen:
                seen.add(s)
                if s.__module__.startswith("jacopy."):
                    out.append(s)
                walk(s)

    walk(Derivation)
    return [Derivation] + out  # the abstract class itself is decided too (K-SAG A, J-002)


def test_every_library_derivation_class_is_decided():
    listed = {f"{c.__module__}.{c.__qualname__}" for c in derivation_table()}
    rejected = set(non_derivation_table())
    assert not listed & rejected
    found = {f"{c.__module__}.{c.__qualname__}" for c in _library_derivation_classes()}
    assert found == listed | rejected, (sorted(found - listed - rejected), sorted((listed | rejected) - found))


def _leibniz_on_functions(D, owners=()):
    from jacopy.oracle import check_equal

    f0, g0 = Form("f", degree=0), Form("g", degree=0)
    return check_equal(Act(D, f0 * g0), Act(D, f0) * g0 + f0 * Act(D, g0), owners=owners).verdict


def _leibniz_on_forms(D, sign):
    from jacopy.oracle import check_equal

    a, b = forms("α β", degree=1)
    return check_equal(Act(D, Wedge(a, b)), Wedge(Act(D, a), b) + Integer(sign) * Wedge(a, Act(D, b))).verdict


def _samples():
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative
    from jacopy.central.algebroid.context import AnchoredVF
    from jacopy.central.objects.vector_field import VectorField

    E_ = algebroid("Eo", Bundle("Eo"))
    (u,) = E_.sections("u")
    # class → (instance, owners, sign on 1-forms or None when it does not act on forms)
    return {
        VectorField: (X, (), None),
        LieBracketVF: (LieBracketVF(X, Y), (), None),
        AnchoredVF: (E_.anchor(u), (E_,), None),
        ExteriorDerivative: (CARTAN_TM.d, (), -1),
        LieDerivative: (CARTAN_TM.lie(X), (), 1),
        Interior: (Interior(X), (), -1),
        MultivectorInterior: (MultivectorInterior(X), (), -1),
    }


#: listed classes the model oracle cannot realize, each with the independent
#: check that stands in for the model one
_NOT_MODELLED = {
    # an abstract graded derivation has no model value; its Leibniz rule
    # (Koszul sign) is checked against an independent sympy evaluator
    Derivation: "tests/test_theorem_validity.py::test_abstract_derivation_leibniz_against_an_independent_evaluator",
}


@pytest.mark.parametrize("cls", sorted(derivation_table(), key=lambda c: c.__name__), ids=lambda c: c.__name__)
def test_every_listed_derivation_satisfies_leibniz_in_the_model(cls):
    if cls in _NOT_MODELLED:
        import pathlib

        path, name = _NOT_MODELLED[cls].split("::")
        src = (pathlib.Path(__file__).resolve().parent.parent / path).read_text(encoding="utf-8")
        assert f"def {name}(" in src
        return
    samples = _samples()
    assert cls in samples, f"add a Leibniz sample for {cls.__name__}"
    D, owners, sign = samples[cls]
    assert is_derivation_operator(D)
    assert _leibniz_on_functions(D, owners) == "AGREE"
    if sign is not None:
        assert _leibniz_on_forms(D, sign) == "AGREE"


def test_second_order_contractions_are_not_derivations():
    a, b = forms("α β", degree=1)
    for P in (MultivectorInterior(Wedge(X, Y)), MultivectorInterior(PVector("P", degree=2))):
        assert not is_derivation_operator(P)

        class Gens:
            generators = (a, b)

        assert isinstance(generators_validity(Gens(), P, Integer(0)).domain, EmptyDomain)
    # the model confirms: ι_{X∧Y} breaks graded Leibniz on α∧β
    assert _leibniz_on_forms(MultivectorInterior(Wedge(X, Y)), 1) == "DISAGREE"
    assert _leibniz_on_forms(MultivectorInterior(Wedge(X, Y)), -1) == "DISAGREE"


# ===================================================================== #
# 3. Identity scanner: default-reject, no silent hole                   #
# ===================================================================== #


@dataclasses.dataclass(frozen=True)
class _Box:
    e: object


class _Holder(Atom):
    __slots__ = ("_p",)

    def __init__(self, p):
        self._p = p

    def _key(self):
        return (self._p,)

    def _repr_inner(self):
        return "holder"


@pytest.mark.parametrize(
    "payload",
    [collections.deque([x]), _Box(x), {x: 1}, typing.NamedTuple("NT", [("e", object)])(x)],
    ids=["deque", "dataclass", "dict-key", "namedtuple"],
)
def test_known_holders_are_read_by_every_scanner(payload):
    node = _Holder(payload)
    assert x in key_exprs(node)
    assert "x" in names_in(node)
    assert "hidden-payload" in {v.code for v in check_node(node)}


def test_unknown_holders_are_refused_by_every_scanner():
    class Opaque:
        def __init__(self, e):
            self.e = e

    node = _Holder(Opaque(x))
    with pytest.raises(JacoPyTypeError):
        key_exprs(node)
    with pytest.raises(JacoPyTypeError):
        names_in(node)
    with pytest.raises(JacoPyTypeError):
        structural_key(node)
    assert {v.code for v in check_node(node)} == {"opaque-key"}


def test_registries_are_seen_at_any_depth_and_cycles_fail_cleanly():
    class Ctx(Atom):
        __slots__ = ("_ctx",)

        def __init__(self, c):
            self._ctx = c

        def _key(self):
            return ("ctx",)

        def _repr_inner(self):
            return "ctx"

    assert "registry-field" in {v.code for v in check_node(Ctx((1, PropertyRegistry())))}

    class Loop:
        def __init__(self):
            self.me = self

        def _key(self):
            return (self,)

    node = _Holder(Loop())
    names_in(node)  # terminates
    with pytest.raises(E.JacoPyValueError):
        structural_key(node)


def _B(q):
    return BracketApply(DerivedBracket(SN, q, degree_Q=1), X, Y)


def test_substitution_into_a_reference_is_refused_not_silent():
    Q, Q2 = Symbol("Q"), Symbol("Q2")
    with pytest.raises(PayloadSubstitutionError):
        substitute(_B(Q), Q, Q2)
    j, k = Symbol("j"), Symbol("k")
    with pytest.raises(PayloadSubstitutionError):
        substitute(IndexedSum(k, (0, 1), _B(j)), j, Symbol("m"))


def test_context_fields_must_be_declared():
    # the calculus back-pointer of d / L_X is declared context (identity = calculus name)
    for node in (CARTAN_TM.d, CARTAN_TM.lie(X)):
        assert "opaque-field" not in {v.code for v in check_node(node)}

    class Undeclared(Atom):
        __slots__ = ("_ctx",)

        def __init__(self):
            self._ctx = object()

        def _key(self):
            return ("u",)

        def _repr_inner(self):
            return "u"

    assert "opaque-field" in {v.code for v in check_node(Undeclared())}


j, k = Symbol("j"), Symbol("k")


def test_S8_structural_key_already_distinguishes_bound_from_free():
    s1, s3 = IndexedSum(j, (0, 1), _B(j)), IndexedSum(k, (0, 1), _B(j))
    assert structural_key(s1) != structural_key(s3)


# ===================================================================== #
# 4. Remaining K findings                                               #
# ===================================================================== #


def test_K24_spoofed_module_is_not_a_library_class():
    Fake = type("Fake", (Atom,), {"__module__": "jacopy.core.expr", "real_linear_edges": True, "_key": lambda s: (), "_repr_inner": lambda s: "fake", "__slots__": ()})
    assert not is_library_class(Fake)
    FakeD = type("FakeD", (Derivation,), {"__module__": "jacopy"})
    assert not is_library_class(FakeD)
    assert is_library_class(Interior)


def test_K25_a_changed_premise_voids_the_conclusion():
    from jacopy.proof.step import ProofStep

    leg = R._infer(x, y, "normalize")
    mid = R._infer(x, y, "sym", premises=[leg])
    top = R._infer(x, y, "trans", premises=[mid])
    assert R.inference_of(top) is not None
    with pytest.raises(E.JacoPyValueError):
        mid.add_child(ProofStep(x, y, "hand"))  # sealed (K-41)
    mid._children.append(ProofStep(x, y, "hand"))  # a private mutation of a premise
    assert R.inference_of(mid) is None and R.inference_of(top) is None


def test_K26_deep_freeze_keeps_namedtuples_and_refuses_unknown_objects():
    NT = collections.namedtuple("NT", "a b")
    step = R._infer(x, y, "lin", params={"p": NT([x], 2)})
    got = R.inference_of(step).params["p"]
    assert type(got) is NT and got.a == (x,)

    class Mut:
        def __init__(self):
            self.v = []

        def __hash__(self):
            return 1

    with pytest.raises(JacoPyTypeError):
        R._make_record("lin", params={"m": Mut()})


def test_K28_cancellation_uses_the_owners_own_metric_and_reports_its_licence():
    from jacopy.central.algebroid.context import EMetric
    from jacopy.proof.declarations import Licence

    Er = algebroid("Er2", Bundle("Er2"), declare=("positive-rank",))
    xs, ys = Er.sections("x y")
    cx = require_generic_section(xs, bundle=Er.bundle, avoid=())
    cy = require_generic_section(ys, bundle=Er.bundle, avoid=())
    assert generic_pairing_factor_cancel_conditions(Er.metric(xs, ys), Integer(1), owner=Er, certificates=(cx, cy), avoid=()) == ()
    other = EMetric("Er2", xs, ys, metric_name="h")  # same algebroid name, another metric
    assert generic_pairing_factor_cancel_conditions(other, Integer(1), owner=Er, certificates=(cx, cy), avoid=())
    assert generic_pairing_factor_cancel_licences(Er) == (Licence(Er, "positive-rank"),)


def test_K29_look_alike_bundle_classes_are_not_equal():
    LookAlike = type("TangentBundle", (Bundle,), {})  # same class NAME, not the class
    tm2 = LookAlike("TM")
    assert tm2 != TM and TangentBundle() == TM


def test_K30_attribute_error_fields_survive():
    import pickle

    e = E.JacoPyAttributeError("m", name="field")
    assert pickle.loads(pickle.dumps(e)).name == "field"


def test_K32_expr_parameters_match_structurally():
    i = Symbol("i")
    R1 = IndexedSum(i, (0, 1), i * i)
    R2 = IndexedSum(i, (0, 1), i * Symbol("$bound_0"))

    class Owner:
        name = "N"
        declarations = frozenset({("r-closure", R1)})

    DeclaringStructure.register(Owner)
    assert declares(Owner(), ("r-closure", R1))
    assert not declares(Owner(), ("r-closure", R2))  # R1 == R2 under the legacy IndexedSum key (S-5)


# ===================================================================== #
# 5. Bounded time on cyclic and deep inputs (every walker)              #
# ===================================================================== #


class _Cyc:
    """A keyed payload object whose identity contains itself."""

    def __init__(self):
        self.me = self

    def _key(self):
        return ("cyc", self)


class _Fresh:
    """A keyed payload whose _key() builds a NEW object on every call
    (an unbounded identity graph; review round 3, P4)."""

    def _key(self):
        return ("fresh", _Fresh())


class _CycNode(Atom):
    __slots__ = ("_p",)

    def __init__(self, p):
        self._p = p

    def _key(self):
        return (self._p,)

    def _repr_inner(self):
        return "cyc"


def _exercise_every_walker():
    """Run in a child process; every walker must finish on cyclic and
    deep inputs (a clean library error counts as finishing)."""
    from jacopy.core.binding import free_vars
    from jacopy.core.expr import Neg
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.proof.step import ProofStep
    from jacopy.proof.validity import derive_validity

    for node in (_CycNode(_Cyc()), _CycNode(_Fresh())):
        for fn in (check_node, names_in, key_exprs, structural_key, free_vars, lambda n: list(iter_identity_nodes(n)), lambda n: substitute(n, x, y)):
            try:
                fn(node)
            except E.JacoPyError:
                pass
    def nest(n):
        e = x
        for _ in range(n):
            e = Neg(e)
        return e

    walkers = (check_node, names_in, structural_key, free_vars, lambda n: substitute(n, x, y))
    for fn in walkers:
        fn(nest(120))  # a realistic depth: must succeed
    for fn in walkers:
        try:
            fn(nest(20000))  # beyond the recursion limit: a clean library error, never a hang
        except E.JacoPyError:
            pass
    a = ProofStep(x, y, "a")
    a.add_child(a)  # a cyclic proof tree
    derive_validity([a])
    step = R._infer(x, y, "normalize")
    for _ in range(20000):  # a premise chain far beyond the recursion limit (review K-44)
        step = R._infer(x, y, "sym", premises=[step])
    assert R.inference_of(step) is not None


def test_every_walker_terminates_on_cyclic_and_deep_inputs():
    import multiprocessing

    ctx = multiprocessing.get_context("fork")
    proc = ctx.Process(target=_exercise_every_walker)
    proc.start()
    proc.join(60)
    alive = proc.is_alive()
    if alive:
        proc.kill()
        proc.join()
    assert not alive, "a walker did not terminate within 60 s on a cyclic / deep input"
    assert proc.exitcode == 0, f"a walker failed with an unexpected error (exit code {proc.exitcode})"
