"""Contract regressions for the gate-2 adversarial review of the phase-1
contracts (audit 2026-10-17 K-SAG, F-review.md). One test (or more)
per finding, named by its id; each would fail on the reviewed HEAD
f3ee0ee."""

from __future__ import annotations

import ast
import copy
import pathlib
import pickle
import types

import pytest

from jacopy.errors import JacoPyAttributeError

import jacopy
import jacopy.errors as E
from jacopy.algebra.commutator import Commutator
from jacopy.algebra.derivation import Act, compose
from jacopy.brackets.base import BracketApply
from jacopy.brackets.derived import DerivedBracket
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, Form, PVector, forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.metric import Metric
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.schouten import SN
from jacopy.core.binding import substitute
from jacopy.core.expr import Atom, Expr, Integer, Neg, Power, Product, Symbol
from jacopy.core.fields import check_node, iter_identity_nodes, key_exprs
from jacopy.core.fresh import names_in
from jacopy.core.hodge import HodgeStar
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.order import precedes, structural_key
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.errors import JacoPyTypeError, MissingDeclarationError, NonGenericProbeError
from jacopy.proof.declarations import DeclaredRule, declares, is_licensed
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.kernel import (
    fresh_generic_function,
    fresh_generic_section,
    is_tangent_vector_field,
    nondegeneracy_source,
    require_generic_function,
)
from jacopy.proof.kernel import record as R
from jacopy.proof.kernel.extensionality import GenericProbe, is_certificate, is_derivation_operator, polynomial_in
from jacopy.proof.validity import EmptyDomain, GenericFunctions, OnDomain, UNIVERSAL, apply_at, generators_validity

reg = PropertyRegistry()
(f,) = functions("f", registry=reg)
X, Y = vector_fields("X Y")
x, y = Symbol("x"), Symbol("y")


# --------------------------------------------------------------------- #
# S-1 (+K-3): the licence is checked when the rule FIRES                  #
# --------------------------------------------------------------------- #

bare = algebroid("E", Bundle("E"))
decl = bare.with_declarations("courant-invariance")
TARGET = Symbol("t_inv")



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
    name = "[C5] review"
    anchor = None

    def __init__(self, owner):
        self.owner = owner

    def matches(self, expr):
        return expr == TARGET

    def rewrite(self, expr):
        return Integer(0)


def test_S1_owner_swap_after_registration_never_fires():
    rule = Inv(decl)
    eng = ExpansionEngine([rule])
    assert eng.expand_once(TARGET)[1] is not None  # licensed: fires
    with pytest.raises(JacoPyAttributeError):
        rule.owner = bare  # sealed at construction (review S-18)
    assert eng.expand_once(TARGET)[1].licence_label == "declared"
    with pytest.raises(MissingDeclarationError):
        ExpansionEngine([_unsealed(rule, bare)])


class Flip(DeclaredRule):
    """A stateful parametric licence (review D7)."""

    licence = "r-closure"
    name = "flip"
    anchor = None

    def __init__(self, owner, first, then):
        self._calls = 0
        self._args = (first, then)
        self.owner = owner

    def licence_args(self):
        self._calls += 1
        return (self._args[0] if self._calls <= 2 else self._args[1],)

    def matches(self, expr):
        return expr == TARGET

    def rewrite(self, expr):
        return Integer(0)


def test_K3_parameters_changed_after_the_checks_are_refused_at_firing():
    Rr, Ss = Symbol("R"), Symbol("S")
    owner = _Owner("N", frozenset({("r-closure", Rr)}))
    eng = ExpansionEngine([Flip(owner, Rr, Ss)])  # construction + registration see R
    with pytest.raises(MissingDeclarationError):
        eng.expand_once(TARGET)  # firing sees S


class _Owner:
    """A caller's structure, opted in nominally."""

    def __init__(self, name, declarations):
        self.name, self.declarations = name, declarations


from jacopy.proof.declarations import DeclaringStructure  # noqa: E402

DeclaringStructure.register(_Owner)


def test_K1_mutable_declaration_sets_are_refused():
    with pytest.raises(JacoPyTypeError):
        Inv(_Owner("N", {"courant-invariance"}))


def test_K20_duck_typed_owners_are_refused():
    with pytest.raises(JacoPyTypeError):
        Inv(types.SimpleNamespace(name="E", declarations=frozenset({"courant-invariance"})))


def test_K2_licence_key_is_final():
    with pytest.raises(JacoPyTypeError):

        class Sneaky(Inv):
            @property
            def licence_key(self):
                return "anchor-morphism"


def test_K4_declaration_keys_match_by_type():
    owner = _Owner("N", frozenset({("r-closure", True)}))
    assert declares(owner, ("r-closure", True))
    assert not declares(owner, ("r-closure", 1))


# --------------------------------------------------------------------- #
# S-2 (+K-10, K-17): one identity scanner                                 #
# --------------------------------------------------------------------- #


def test_S2_probe_hidden_in_a_derived_bracket_is_seen():
    g = Symbol("g")
    claim = BracketApply(DerivedBracket(SN, g, degree_Q=1), X, Y)
    assert g in key_exprs(claim) and "g" in names_in(claim)
    assert any(n == g for n in iter_identity_nodes(claim))
    with pytest.raises(NonGenericProbeError):
        require_generic_function(g, avoid=(claim,), registry=reg)
    assert fresh_generic_function(avoid=(claim,), hint="g").atom.name != "g"
    assert {v.code for v in check_node(claim)} == set()  # a declared reference (no hidden payload); the parametric name is not identity (K1-16, phase 2)
    Q2 = Symbol("Q2")
    assert structural_key(claim) != structural_key(BracketApply(DerivedBracket(SN, Q2, degree_Q=1), X, Y))


def test_K10_names_in_payload_are_avoided():
    om = forms("ω", degree=1)[0]
    claim = HodgeStar(om, 3, metric=Metric("g9"))
    assert "g9" in names_in(claim)


class _Keyed:
    def __init__(self, e):
        self.e = e

    def _key(self):
        return ("keyed", self.e)


class _PayloadNode(Atom):
    """Hidden payload through a keyed object (review F2)."""

    __slots__ = ("_p",)

    def __init__(self, p):
        self._p = p

    def _key(self):
        return (self._p,)

    def _repr_inner(self):
        return "payload"


class _DictKeyNode(_PayloadNode):
    """An Expr used as a dict KEY inside the identity (review F3)."""

    __slots__ = ()

    def _key(self):
        return ({self._p: 1}.items().__iter__().__next__(),)


class _UnkeyedNode(Atom):
    """An Expr field outside the identity (review F1)."""

    __slots__ = ("_x", "_cache")

    def __init__(self, xx, cache):
        self._x, self._cache = xx, cache

    def _key(self):
        return (self._x,)

    @property
    def rewritable_slots(self):
        return (self._x,)

    def with_slots(self, xx):
        return _UnkeyedNode(xx, self._cache)

    def _repr_inner(self):
        return "unkeyed"


class _CtxNode(Atom):
    """A registry stored under another name (review F4)."""

    __slots__ = ("_ctx",)

    def __init__(self, ctx):
        self._ctx = ctx

    def _key(self):
        return ("ctx",)

    def _repr_inner(self):
        return "ctx"


def test_K17_gate_sees_every_hidden_field():
    codes = lambda n: {v.code for v in check_node(n)}  # noqa: E731
    assert "hidden-payload" in codes(_PayloadNode(_Keyed(x)))
    assert "hidden-payload" in codes(_PayloadNode({x: 1}))
    assert "unkeyed-field" in codes(_UnkeyedNode(x, y))
    assert "registry-field" in codes(_CtxNode(PropertyRegistry()))


# --------------------------------------------------------------------- #
# S-3: caller classes grant no kernel fact                               #
# --------------------------------------------------------------------- #


class _UserLinear(Atom):
    __slots__ = ("_a",)
    real_linear_edges = True

    def __init__(self, a):
        self._a = a

    @property
    def rewritable_slots(self):
        return (self._a,)

    def with_slots(self, a):
        return _UserLinear(a)

    def _key(self):
        return (self._a,)

    def _repr_inner(self):
        return "inv"


class _UserPair(Symbol):
    __slots__ = ()
    definitionally_nondegenerate = True


class _UserField(Symbol):
    __slots__ = ()
    acts_as_tangent_vector_field = True


def test_S3_class_attributes_of_caller_classes_are_ignored():
    assert not polynomial_in(_UserLinear(x), (x,))
    assert nondegeneracy_source(_UserPair("p")) is None
    assert not is_tangent_vector_field(_UserField("V"))
    # the recorded channel still works: a registry declaration is a hypothesis
    from jacopy.core.properties import NonDegenerate

    r = PropertyRegistry()
    r.declare(_UserPair("p"), NonDegenerate())
    assert nondegeneracy_source(_UserPair("p"), r) is not None


# --------------------------------------------------------------------- #
# S-4 (+K-6): agreement on generators needs derivations                  #
# --------------------------------------------------------------------- #


class _Gens:
    generators = (x, y)


def test_S4_non_derivations_conclude_nothing():
    P = Symbol("P")  # ∂²ₓ: P(x) = P(y) = 0, P(x·x) = 2
    v = generators_validity(_Gens(), P, Integer(0))
    assert v == OnDomain(EmptyDomain())
    assert apply_at(v, P, Integer(0), Act(P, x * x)) is None
    assert apply_at(v, P, Integer(0), Act(P, Integer(1))) is None  # not even constants
    assert isinstance(generators_validity(_Gens(), compose(X, X), Integer(0)).domain, EmptyDomain)
    assert isinstance(generators_validity(_Gens(), Power(X, Integer(2)), Integer(0)).domain, EmptyDomain)


def test_S4_derivations_keep_the_generated_domain():
    d, iX = CARTAN_TM.d, Interior(X)

    class FunctionGens:  # homogeneous FUNCTION generators (a vector field acts on functions)
        generators = (Form("f", degree=0), Form("g", degree=0))

    class FormGens:  # homogeneous 1-form generators
        generators = tuple(forms("α β", degree=1))

    for lhs, rhs, gens in (
        (X, Y, FunctionGens),
        (Neg(X), Product(Integer(2), Y), FunctionGens),
        (d, d, FormGens),
        (Commutator(d, iX), CARTAN_TM.lie(X), FormGens),
    ):
        assert is_derivation_operator(lhs) and is_derivation_operator(rhs), (lhs, rhs)
        assert not isinstance(generators_validity(gens(), lhs, rhs).domain, EmptyDomain)
    # untyped / inhomogeneous generators, or form generators for a vector field: nothing
    assert isinstance(generators_validity(_Gens(), X, Y).domain, EmptyDomain)
    assert isinstance(generators_validity(FormGens(), X, Y).domain, EmptyDomain)
    assert not is_derivation_operator(Symbol("P"))
    E_ = algebroid("Es", Bundle("Es"))
    (u,) = E_.sections("u")
    assert not is_derivation_operator(u)  # a section of E ≠ TM


def test_K6_forged_generic_functions_with_a_section_certificate():
    E_ = algebroid("Ek", Bundle("Ek"))
    cert = fresh_generic_section(bundle=E_.bundle, avoid=(X, Y))
    gf = object.__new__(GenericFunctions)
    object.__setattr__(gf, "_cert", cert)
    assert generators_validity(gf, X, Y) != UNIVERSAL


# --------------------------------------------------------------------- #
# S-5: the order is consistent with == only once IndexedSum keys by it    #
# --------------------------------------------------------------------- #


# --------------------------------------------------------------------- #
# M-1: one multilinearity table                                          #
# --------------------------------------------------------------------- #


def test_M1_polynomial_table():
    E_ = algebroid("Ep", Bundle("Ep"))
    u, v, z = E_.sections("u v z")
    om = forms("ω", degree=1)[0]
    assert polynomial_in(Power(E_.metric(z, u), Integer(2)), (u, v))  # natural power
    assert not polynomial_in(Power(E_.metric(z, u), Integer(-1)), (u, v))
    assert not polynomial_in(Power(E_.metric(z, z), u), (u, v))  # probe in the exponent
    assert polynomial_in(Wedge(om, om), (u,))
    assert polynomial_in(Pairing(om, u), (u, v))
    assert polynomial_in(Act(Interior(u), om), (u, v))
    assert not polynomial_in(Commutator(u, z), (u, v))  # not in the table


# --------------------------------------------------------------------- #
# M-2: binders over VectorField / Form / PVector dummies                  #
# --------------------------------------------------------------------- #


def test_M2_alpha_rename_for_named_atom_dummies():
    for dummy, other in ((X, Y), (Form("a", degree=1), Form("b", degree=1)), (PVector("P", degree=2), PVector("Q", degree=2))):
        S = IndexedSum(dummy, (0, 1), dummy * other)
        got = substitute(S, other, dummy)  # capture bait
        assert isinstance(got, IndexedSum) and got.dummy != dummy and type(got.dummy) is type(dummy)
        assert getattr(got.dummy, "degree", None) == getattr(dummy, "degree", None)


# --------------------------------------------------------------------- #
# K-8, K-9, K-14: kernel records and certificates                        #
# --------------------------------------------------------------------- #


def test_K8_children_changed_after_the_record_void_it():
    leg = R._infer(x, y, "normalize")
    step = R._infer(x, y, "trans", premises=[leg])
    assert R.inference_of(step) is not None
    from jacopy.proof.step import ProofStep

    with pytest.raises(E.JacoPyValueError):
        step.add_child(ProofStep(x, y, "hand"))  # a minted step is sealed (K-41)
    step._children.append(ProofStep(x, y, "hand"))  # a private-field mutation still voids the record
    assert R.inference_of(step) is None
    with pytest.raises(E.JacoPyValueError):
        R._attach(ProofStep(x, y, "lin"), R._make_record("lin", premises=[leg]))


def test_K9_params_are_deep_frozen():
    coeffs = [x, y]
    step = R._infer(x, y, "lin", params={"coeffs": coeffs, "meta": {"k": [1]}})
    coeffs.append(Symbol("z"))
    rec = R.inference_of(step)
    assert rec.params["coeffs"] == (x, y)
    assert rec.params["meta"] == (("k", (1,)),)
    with pytest.raises(JacoPyTypeError):
        R._make_record("lin", params={"bad": bytearray(b"x")})


def test_K14_object_new_forgeries_are_not_genuine():
    forged = object.__new__(GenericProbe)
    assert not is_certificate(forged)
    rec = object.__new__(R.InferenceRecord)
    from jacopy.proof.step import ProofStep

    with pytest.raises(JacoPyTypeError):
        R._attach(ProofStep(x, y, "lin"), rec)


# --------------------------------------------------------------------- #
# K-13, K-16: avoid sets are explicit and complete                        #
# --------------------------------------------------------------------- #


def test_K13_avoid_is_required():
    with pytest.raises(TypeError):
        require_generic_function(f, registry=reg)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        fresh_generic_function()  # type: ignore[call-arg]


def test_K16_probe_avoids_undeclared_expr_arguments():
    from jacopy.central.objects.operand import operand_roles

    @operand_roles(vectors=("V",), probes=("h",))
    def prover(V, extra, h=None, registry=None):
        return V

    from jacopy.central.objects.probe import ProbeFunction

    p = ProbeFunction("p")
    with pytest.raises(NonGenericProbeError):
        prover(X, p, p)  # the probe IS the undeclared argument
    assert prover(X, Symbol("other"), p) == X


# --------------------------------------------------------------------- #
# K-18, K-19: errors                                                      #
# --------------------------------------------------------------------- #


class _SlottedError(E.JacoPyError):
    __slots__ = ("payload",)

    def __init__(self, payload):
        super().__init__("slotted")
        self.payload = payload


def test_K18_slot_payload_survives_reconstruction():
    e = _SlottedError((1, x))
    for back in (copy.copy(e), copy.deepcopy(e), pickle.loads(pickle.dumps(e))):
        assert back.payload == (1, x)


CONTRACT_MODULES = [
    "errors.py",
    "core/fields.py",
    "core/fresh.py",
    "core/binding.py",
    "core/order.py",
    "central/objects/operand.py",
    "central/objects/probe.py",
    "proof/declarations.py",
    "proof/validity.py",
    "proof/kernel/__init__.py",
    "proof/kernel/record.py",
    "proof/kernel/extensionality.py",
]
BUILTINS = {"TypeError", "ValueError", "AttributeError", "RuntimeError", "KeyError", "AssertionError", "Exception", "IndexError", "LookupError"}


@pytest.mark.parametrize("rel", CONTRACT_MODULES)
def test_K19_contract_modules_raise_only_the_hierarchy(rel):
    path = pathlib.Path(jacopy.__file__).parent / rel
    bad = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(exc, ast.Name) and exc.id in BUILTINS:
                bad.append(f"{rel}:{node.lineno} raise {exc.id}")
    assert not bad, bad


def test_S1_fire_declared_goes_through_the_same_gate():
    # the generalized helper fire_declared fires through ExpansionEngine.expand_once,
    # i.e. registration + _fire: both gates apply (verifier gate 1, item 2)
    from jacopy.packages.generalized._cited_rule import fire_declared

    rule = Inv(decl)
    assert fire_declared(rule, TARGET).after == Integer(0)
    with pytest.raises(MissingDeclarationError):
        fire_declared(_unsealed(rule, bare), TARGET)
