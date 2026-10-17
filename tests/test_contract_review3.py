"""Contract: gate-2 round-3 closures (audit 2026-10-17 K-SAG,
F-review-3.md). Every class is closed with a test DERIVED FROM THE
CLASS DEFINITION — generated composites checked against the model
oracle, randomly nested payload holders checked against every scanner —
not only with the reported instance."""

from __future__ import annotations

import collections
import dataclasses
import enum
import functools
import random
import types
import typing

import pytest

import jacopy.errors as E
from jacopy.algebra.commutator import Commutator
from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, Form, forms, vector_fields
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.multivector_interior import MultivectorInterior
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.core.binding import BoundVar, free_vars
from jacopy.core.expr import Atom, Integer, Neg, Product, Sum, Symbol
from jacopy.core.fields import check_node, iter_identity_nodes, key_exprs
from jacopy.core.fresh import names_in
from jacopy.proof.declarations import DeclaredRule, assert_fire_licensed, contained_rules
from jacopy.proof.expansion import Definition, ExpansionEngine, ExplicitAssumption
from jacopy.proof.kernel import record as R
from jacopy.proof.kernel.extensionality import (
    ZERO_SIGNATURE,
    derivation_signature,
    fresh_generic_function,
    function_extensionality_conditions,
    is_tangent_vector_field,
)
from jacopy.proof.validity import EmptyDomain, derive_validity, generators_validity

sp = pytest.importorskip("sympy")

X, Y = vector_fields("X Y")
EO = algebroid("Eo3", Bundle("Eo3"))
(U,) = EO.sections("u")


# ===================================================================== #
# S-9 (+K-45): every generated composite the decision accepts is a       #
# derivation in the model; the oracle must AGREE (UNSUPPORTED = failure) #
# ===================================================================== #


def _bases():
    return [
        CARTAN_TM.d,
        CARTAN_TM.lie(X),
        Interior(X),
        MultivectorInterior(Y),
        X,
        LieBracketVF(X, Y),
        EO.anchor(U),
        Integer(0),
    ]


def _compose(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        return rng.choice(_bases())
    r = rng.random()
    a = _compose(rng, depth - 1)
    if r < 0.35:
        return Sum(a, _compose(rng, depth - 1))
    if r < 0.5:
        return Neg(a)
    if r < 0.65:
        return Product(Integer(rng.choice((2, -3))), a)
    return Commutator(a, _compose(rng, depth - 1))


def _oracle(lhs, rhs):
    from jacopy.oracle import check_equal

    return check_equal(lhs, rhs, owners=(EO,)).verdict


def _composites():
    rng = random.Random(20261017)
    out, seen = [], set()
    while len(out) < 36:
        c = _compose(rng, 2)
        if c in seen:
            continue
        seen.add(c)
        out.append(c)
    return out


@pytest.mark.parametrize("op", _composites(), ids=lambda c: repr(c)[:60])
def test_accepted_composites_are_derivations_in_the_model(op):
    sig = derivation_signature(op)
    if sig is None or sig == ZERO_SIGNATURE:
        return  # refused (or zero): nothing is concluded from it
    f0, g0 = Form("f", degree=0), Form("g", degree=0)
    assert _oracle(Act(op, f0 * g0), Act(op, f0) * g0 + f0 * Act(op, g0)) == "AGREE", op
    degree, domain = sig
    if domain == "forms":
        a, b = forms("α β", degree=1)
        from jacopy.core.wedge import Wedge

        lhs = Act(op, Wedge(a, b))
        rhs = Wedge(Act(op, a), b) + Integer((-1) ** (degree % 2)) * Wedge(a, Act(op, b))
        assert _oracle(lhs, rhs) == "AGREE", op


def test_mixed_degrees_and_inhomogeneous_generators_conclude_nothing():
    d, L = CARTAN_TM.d, CARTAN_TM.lie(X)
    assert derivation_signature(Sum(d, L)) is None  # review S-9: d + L_X
    assert derivation_signature(Commutator(Sum(d, L), Interior(X))) is None  # K-45
    alpha = forms("α", degree=1)[0]

    class Gens:
        generators = (Sum(Form("f", degree=0), alpha),)  # f + α: inhomogeneous

    assert isinstance(generators_validity(Gens(), d, d).domain, EmptyDomain)
    # independent check (sympy, R², X = ∂x, f = −y, α = y dx + x dy = d(xy)):
    # (d + L_X)(f + α) = 0, but d((f + α)²) = d(2fα) has dx∧dy-part 2y ≠ 0
    x, y = sp.symbols("x y")
    f, (a1, a2) = -y, (y, x)
    assert sp.diff(f, x) == 0  # L_X f = X(f) = 0
    df = (sp.diff(f, x), sp.diff(f, y))
    da = sp.diff(a2, x) - sp.diff(a1, y)
    assert sp.simplify(df[0] + 0) == 0 and sp.simplify(df[1] + 1) == 0 and da == 0  # d f = −dy … cancelled by the L_X α part
    two_f_a = (2 * f * a1, 2 * f * a2)
    assert sp.simplify(sp.diff(two_f_a[1], x) - sp.diff(two_f_a[0], y) - 2 * y) == 0


# ===================================================================== #
# S-10 (+K-42, K-43): randomly nested holders, every scanner sees all    #
# ===================================================================== #


@dataclasses.dataclass(frozen=True)
class _Box:
    v: object


class _Keyed:
    def __init__(self, v):
        self.v = v

    def _key(self):
        return ("keyed", self.v)


_NT = typing.NamedTuple("_NT", [("a", object), ("b", object)])


class _Holder(Atom):
    __slots__ = ("_p",)

    def __init__(self, p):
        self._p = p

    def _key(self):
        return (self._p,)

    def _repr_inner(self):
        return "holder"


def _hashable(v):
    try:
        hash(v)
        return True
    except TypeError:
        return False


def _nest(rng, leaves, depth):
    if depth == 0 or not leaves:
        return leaves.pop() if leaves else 0
    kind = rng.choice(["box", "tuple", "list", "dict", "dictkey", "frozenset", "proxy", "deque", "nt", "keyed"])
    a = _nest(rng, leaves, depth - 1)
    b = _nest(rng, leaves, depth - 1)
    return {
        "box": lambda: _Box((a, b)),
        "tuple": lambda: (a, b),
        "list": lambda: [a, b],
        "dict": lambda: {"a": a, "b": b},
        "dictkey": lambda: {a: 1, "b": b} if _hashable(a) else {"a": a, "b": b},
        "frozenset": lambda: frozenset(x for x in (a, b) if _hashable(x)) | frozenset({0}),
        "proxy": lambda: types.MappingProxyType({"a": a, "b": b}),
        "deque": lambda: collections.deque([a, b]),
        "nt": lambda: _NT(a, b),
        "keyed": lambda: _Keyed((a, b)),
    }[kind]()


def _placed(p):
    out = []

    def walk(v):
        if isinstance(v, Symbol):
            out.append(v)
        elif isinstance(v, _Box):
            walk(v.v)
        elif isinstance(v, _Keyed):
            walk(v.v)
        elif isinstance(v, (tuple, list, frozenset, collections.deque)):
            for x in v:
                walk(x)
        elif isinstance(v, (dict, types.MappingProxyType)):
            for k, x in v.items():
                walk(k)
                walk(x)

    walk(p)
    return out


@pytest.mark.parametrize("seed", range(60))
def test_every_placed_expr_is_seen_by_every_scanner(seed):
    rng = random.Random(seed)
    leaves = [Symbol(f"s{seed}_{i}") for i in range(rng.randint(3, 9))]
    payload = _nest(rng, list(leaves), rng.randint(2, 4))
    placed = _placed(payload)
    node = _Holder(payload)
    seen_key = key_exprs(node)
    names = names_in(node)
    walked = list(iter_identity_nodes(node))
    report = check_node(node)
    hidden = {v.detail for v in report if v.code == "hidden-payload"}
    try:
        hash(node)
        hashable = True
    except TypeError:
        hashable = False  # an Expr whose key is unhashable breaks the Expr contract: the gate says so
        assert "unhashable-key" in {v.code for v in report}, seed
    fv = free_vars(node) if hashable else None
    for e in placed:
        assert e in seen_key, (seed, e)
        assert e.name in names, (seed, e)
        assert any(n == e for n in walked), (seed, e)
        assert repr(e) in hidden, (seed, e)
        if fv is not None:
            assert BoundVar("atom", e) in fv, (seed, e)


def test_three_dataclass_boxes_keep_every_expr():
    x, y, z = Symbol("x"), Symbol("y"), Symbol("z")
    node = _Holder((_Box(x), _Box(y), _Box(z)))
    assert {x, y, z} <= set(key_exprs(node))
    from jacopy.core.binding import substitute

    with pytest.raises(E.PayloadSubstitutionError):
        substitute(node, x, Symbol("w"))  # hidden payload: refused, not a silent no-op


def test_subclassed_holders_and_leaves_are_refused():
    x = Symbol("x")

    class EmptyTuple(tuple):
        def __iter__(self):
            return iter(())

    class EmptyDict(dict):
        def items(self):
            return []

    class IntWithExpr(int):
        pass

    iw = IntWithExpr(3)
    iw.e = x

    class Color(enum.Enum):
        RED = x

    for payload in (EmptyTuple((x,)), EmptyDict({"k": x}), iw):
        with pytest.raises(E.JacoPyTypeError):
            key_exprs(_Holder(payload))
    assert x in key_exprs(_Holder(Color.RED))  # an enum member's non-leaf value is entered


# ===================================================================== #
# S-11 (+K-46): tangency only from the library TangentBundle            #
# ===================================================================== #


def test_tangency_is_not_claimed_by_a_caller_bundle():
    class LyingBundle(Bundle):
        @property
        def is_tangent(self):
            return True

    class MyTM(TangentBundle):
        pass

    cert = fresh_generic_function(avoid=())
    for b in (LyingBundle("E"), MyTM()):
        u = VectorField("u", bundle=b)
        assert not is_tangent_vector_field(u)
        assert derivation_signature(u) is None
        assert function_extensionality_conditions(u, cert)
    assert is_tangent_vector_field(X)


# ===================================================================== #
# S-12: "declared" only for a structure's licence                       #
# ===================================================================== #


T12 = Symbol("t12")


class _MyAxiom(Definition):
    name = "my-axiom"
    role = "assumption"
    anchor = None

    def __init__(self, owner):
        self.owner = owner

    def matches(self, e):
        return e == T12

    def rewrite(self, e):
        return Integer(0)


def _requires(rule):
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.result import Goal, ProofResult

    out, steps = ExpansionEngine([rule]).expand(T12)
    return ProofResult.from_chain(ProofChain(steps), Goal(T12, out), status="CLOSED").requires


def test_the_callers_rules_are_never_a_structures_declaration():
    bare = algebroid("E12", Bundle("E12"))
    kinds = {a.kind for a in _requires(_MyAxiom(bare))}
    assert "caller" in kinds and "declared" not in kinds
    kinds = {a.kind for a in _requires(ExplicitAssumption(T12))}
    assert "caller" in kinds and "declared" not in kinds


def test_a_licensed_declared_rule_is_declared():
    decl = algebroid("E12b", Bundle("E12b"), declare=("courant-invariance",))

    class Inv(DeclaredRule):
        licence = "courant-invariance"
        name = "[C5] r3"
        anchor = None

        def __init__(self, owner):
            self.owner = owner

        def matches(self, e):
            return e == T12

        def rewrite(self, e):
            return Integer(0)

    kinds = {a.kind for a in _requires(Inv(decl))}
    assert "declared" in kinds and "caller" not in kinds


# ===================================================================== #
# K-36: rules are found however they are held                           #
# ===================================================================== #


def test_rules_are_found_in_every_holder():
    inner = ExplicitAssumption(Symbol("q"))
    for holder in ({"r": inner}, ((inner,),), functools.partial(lambda r: r, inner)):
        class W(Definition):
            name = "w"

            def __init__(self, h):
                self.h = h

            def matches(self, e):
                return False

            def rewrite(self, e):
                return e

        assert inner in contained_rules(W(holder))

    def make():
        captured = inner
        return lambda: captured

    class C(Definition):
        name = "c"

        def __init__(self):
            self.f = make()

        def matches(self, e):
            return False

        def rewrite(self, e):
            return e

    assert inner in contained_rules(C())


def test_a_declared_rule_hidden_in_a_dict_is_still_gated():
    bare = algebroid("E36", Bundle("E36"))

    class Inv(DeclaredRule):
        licence = "courant-invariance"
        name = "[C5] k36"
        anchor = None

        def __init__(self, owner):
            self.owner = owner

        def matches(self, e):
            return e == T12

        def rewrite(self, e):
            return Integer(0)

    forged = object.__new__(Inv)
    forged.owner = bare

    class Wrap(Definition):
        name = "wrap"

        def __init__(self, rules):
            self.rules = rules

        def matches(self, e):
            return e == T12

        def rewrite(self, e):
            return Integer(0)

    with pytest.raises(E.MissingDeclarationError):
        assert_fire_licensed(Wrap({"k": (forged,)}))


# ===================================================================== #
# K-40, K-41, K-44                                                      #
# ===================================================================== #


def test_K40_only_a_cited_theorem_bounds_the_validity():
    from jacopy.proof.step import ProofStep, _mint
    from jacopy.proof.validity import GeneratedSubalgebra, OnDomain

    class S:
        def __init__(self, validity):
            self.validity, self.children, self.cites = validity, (), None

    x = Symbol("x")
    restricted = OnDomain(GeneratedSubalgebra([x]))
    step = ProofStep(x, x, "fake-citation", cites=object())
    step._children.append(S(restricted))  # (a restricted derivation under it)
    _mint(step)
    assert derive_validity([step]) == restricted  # cites=object() is no citation boundary


def test_K41_minted_steps_are_sealed():
    from jacopy.proof.step import ProofStep, _mint

    x = Symbol("x")
    s = _mint(ProofStep(x, x, "r"))
    with pytest.raises(E.JacoPyValueError):
        s.add_child(ProofStep(x, x, "late"))


def test_K44_inference_of_handles_deep_premise_chains():
    x, y = Symbol("x"), Symbol("y")
    step = R._infer(x, y, "normalize")
    for _ in range(5000):
        step = R._infer(x, y, "sym", premises=[step])
    assert R.inference_of(step) is not None
